"""Matched original-minus-reversed contrast with independent wait-account parity."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from tools.role603_report import COST, KEY
from tools.role604_flip import FLIP, ORIGINAL, ROOT, pairs


def read_book(path):
    book = pd.read_csv(path).set_index(KEY)
    assert book.index.is_unique
    for residual in (book.net-book.open_balance+book.wait_balance,
                     book.net-book.direct-book.downstream, book.net-book.gross+book[COST].sum(axis=1)):
        np.testing.assert_allclose(residual, 0, rtol=0, atol=1e-6)
    return book


def compare(year, manifest, original, flipped):
    assert len(original) == len(flipped) == 4*len(manifest)
    rows = []
    for r in manifest:
        s = r['side']
        for seed in (7,19):
            row = dict(year=year, side=s, seed=seed, case_ns=r['case'], control_ns=r['control'])
            for k in ('case','control'):
                a = original.loc[(r[k],s,seed)]
                b = flipped.loc[(r[k],FLIP[s],seed)]
                assert a.origin7 == b.origin7 == int(k=='case') and a.year == b.year == year
                np.testing.assert_allclose(a.wait_balance, b.wait_balance, rtol=0, atol=1e-6)
                for arm, tick in [('original',a), ('inverse',b)]:
                    row[f'{arm}_{k}'] = tick.net
                    row[f'{arm}_{k}_filled'] = int(tick.filled)
                row[k+'_direction'] = a.net-b.net
                row[k+'_direct'] = a.direct-b.direct
                row[k+'_downstream'] = a.downstream-b.downstream
            for arm in ('original','inverse'):
                row[arm+'_gap'] = row[arm+'_case']-row[arm+'_control']
            row['contrast'] = row['original_gap']-row['inverse_gap']
            row['direct_contrast'] = row['case_direct']-row['control_direct']
            row['downstream_contrast'] = row['case_downstream']-row['control_downstream']
            np.testing.assert_allclose(row['contrast'],row['direct_contrast']+row['downstream_contrast'],atol=1e-6)
            rows.append(row)
    return rows


def describe(df):
    metrics = ['original_case','original_control','inverse_case','inverse_control',
               'original_gap','inverse_gap','contrast','case_direction','control_direction',
               'direct_contrast','downstream_contrast']
    return {str(seed):dict(n=len(g), **g[metrics].mean().to_dict(),
                           fills={k:int(g[k].sum()) for k in g if k.endswith('_filled')},
                           wins=int((g.contrast>=.01).sum()),losses=int((g.contrast<=-.01).sum()))
            for seed,g in df.groupby('seed')}


def report(src):
    data = []
    for year in range(2020,2024):
        filename = f'cases-{year}.csv'
        data.extend(compare(year,pairs(year),read_book(ORIGINAL/filename),read_book(src/filename)))
    df = pd.DataFrame(data)
    assert not df.duplicated(['case_ns','seed']).any() and len(df) == 2*85
    return dict(decision='direction_train_diagnostic_no_promotion',overall=describe(df),
                by_year={str(y):describe(g) for y,g in df.groupby('year')},
                by_original_side={s:describe(g) for s,g in df.groupby('side')})


if __name__ == '__main__':
    (Path(sys.argv[1])/'result.json').write_text(
        json.dumps(report(ROOT/'604_flipped_side'),indent=2,allow_nan=False)+'\n')
