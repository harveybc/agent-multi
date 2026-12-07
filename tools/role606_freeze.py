"""Recreate 599 at step 128 and require both the original trajectory and actions."""
import json
from pathlib import Path
import sys

import numpy as np
from role599_critic_fork import run,p
from role601_open_wait import BASE,PINS


def freeze(seed,dest):
    dest.mkdir(parents=True,exist_ok=True)
    got,ids=run(seed,dest,export_final=True)
    ref=BASE/f'docs/work_plan/599_critic_fork/seed-{seed}.json'
    assert p.read(ref)==p.read(dest/ref.name)
    src=Path.home()/f'.local/state/agent-multi/attribution600/actions-{seed}.npz'
    assert p.file_sha(src)==PINS[seed]
    with np.load(src) as prev:
        np.testing.assert_array_equal(prev['ids'],ids)
        for arm,stream in got.items():
            np.testing.assert_array_equal(prev[arm],stream)
    return dict(seed=seed,source_trajectory=p.file_sha(ref),reference_actions=PINS[seed],
                models={arm:p.file_sha(dest/f'{seed}-{arm}.pt') for arm in got})


if __name__=='__main__':
    dest=Path(sys.argv[1])
    seed=int(sys.argv[2])
    receipt=freeze(seed,dest)
    (dest/f'actors-{seed}.json').write_text(json.dumps(receipt,indent=2)+'\n')
