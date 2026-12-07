"""Invert only the initial direction on the sealed 603 matched population."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1] / 'docs/work_plan'
ORIGINAL = ROOT / '603_matched_clock'
SEAL = '2e68d617ded739c7df2ee56db2a7c8facc65c75ec677badb3cb0b6258b059816'
FLIP = {'BUY': 'SELL', 'SELL': 'BUY'}


def pairs(year):
    manifest = (ORIGINAL / 'seal.json').read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == SEAL
    name = f'plan-{year}.json'
    raw = (ORIGINAL / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == json.loads(manifest)[name]
    return [r for r in json.loads(raw) if r['status'] == 'matched']


if __name__ == '__main__':
    from role602_crossed_open import run
    year = int(sys.argv[1])
    rows = pairs(year)
    panel = {(r[key], FLIP[r['side']]): origin for r in rows for key, origin in [('case', {7}), ('control', set())]}
    assert len(panel) == 2*len(rows)
    run(year, Path(sys.argv[2]), panel=panel)
