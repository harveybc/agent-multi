"""Serialize GPU reconstruction and overlap it with independent CPU ledger replays."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys


def main(dest, captured):
    tools=Path(__file__).resolve().parent
    env=dict(os.environ,PYTHONPATH=str(tools.parent),CUBLAS_WORKSPACE_CONFIG=':4096:8',
             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def execute(script,*args,cpu=False):
        subprocess.run([sys.executable,str(tools/script),*args,str(dest)],
                       cwd=tools.parent,env=dict(env,CUDA_VISIBLE_DEVICES='') if cpu else env,check=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs=[]
        for s in captured or ('19','7'):
            if not captured:
                execute('role600_capture.py',s)
            for order in ('forward','reverse'):
                jobs.append(pool.submit(execute,'role600_attribution.py',s,order,cpu=True))
        for job in jobs:
            job.result()


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(),sys.argv[2:])
