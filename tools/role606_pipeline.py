"""Build the fixed forward panel alongside the two sequential GPU reconstructions."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys


def main(dest):
    root=Path(__file__).resolve().parents[1]
    env=dict(os.environ,PYTHONPATH=str(root),CUBLAS_WORKSPACE_CONFIG=':4096:8',
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    def execute(args,cpu=False):
        subprocess.run([sys.executable,*args],cwd=root,env=dict(env,CUDA_VISIBLE_DEVICES='') if cpu else env,check=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        building=pool.submit(execute,['-m','tools.role606_inputs',str(dest)],True)
        for seed in (7,19):
            execute(['tools/role606_freeze.py',str(dest),str(seed)])
        building.result()
    execute(['tools/role606_forward.py',str(dest)])


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
