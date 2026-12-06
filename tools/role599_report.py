"""Summarize both completed, matched forks without cherry-picking the update."""
import json
import sys
from pathlib import Path


def summarize(items):
    out = []
    if sorted(x['seed'] for x in items) != [7,19]:
        raise ValueError('both prespecified seeds required')
    for trial in items:
        steps=trial['steps']
        if set(steps)!=set(map(str,[0,1,16,64,128])):
            raise ValueError('incomplete path')
        for i,s in steps.items():
            if s['fixed']['q_and_target_l2']!=0 or s['fixed']['q_probe_mae']!=0:
                raise ValueError('frozen critic moved')
            if int(i)<=1 and any(s['different_actions'].values()):
                raise ValueError('unpaired initial actions')
        initial=steps['0']['native']['VALIDATION']['ret']
        s=steps['128']
        n,f=(s[k]['VALIDATION'] for k in ('native','fixed'))
        out.append(dict(seed=trial['seed'],initial=initial,native=n,fixed=f,
                        fixed_minus_native_pp=f['ret']-n['ret'],
                        paired_flips=s['different_actions']['VALIDATION']))
    return dict(decision='paired_diagnostic_no_promotion',endpoint=128,rows=out)


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]/'docs/work_plan/599_critic_fork'
    rows=[json.loads((root/f'seed-{s}.json').read_text()) for s in (7,19)]
    (Path(sys.argv[1])/'result.json').write_text(json.dumps(summarize(rows),indent=2,allow_nan=False)+'\n')
