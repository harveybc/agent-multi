"""Reconstruct and verify the two final action streams, without selecting weights."""
import json
import sys
from pathlib import Path

import numpy as np
from role599_critic_fork import run

if __name__=='__main__':
    seed,dest=int(sys.argv[1]),Path(sys.argv[2])
    pair,ids=run(seed,dest)
    ref=Path(__file__).resolve().parents[1]/'docs/work_plan/599_critic_fork'/f'seed-{seed}.json'
    assert json.loads(ref.read_text())==json.loads((dest/ref.name).read_text())
    assert len(ids)==6207 and np.all(np.diff(ids)>0)
    np.savez_compressed(dest/f'actions-{seed}.npz',ids=ids,**pair)
