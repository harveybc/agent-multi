"""Run fixed probe swaps as soon as each retained checkpoint pair has a committed receipt."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
import torch
from tools.role620_h4_manifest import read
from tools.role646_transplant import run


def inspect(job):
    root,arm,seed,role,a,b=job
    torch.set_num_threads(1)
    result=run(root,arm,seed,role,a,b,root/"panels",read(Path("/var/tmp/role638.dst-01/recipe.json")))
    out=name(job);tmp=out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,allow_nan=False));tmp.replace(out)


def name(job):
    root,arm,seed,role,a,b=job
    return root/"interventions"/f"{arm}-{seed}-{role}-{a}-{b}.json"


if __name__=="__main__":
    root=Path(sys.argv[1]);os.umask(0o077);(root/"interventions").mkdir(exist_ok=True)
    jobs=[(root,arm,s,r,a,b) for arm in ("last","window") for s in (7,19,43)
          for r in ("CLOSE_BUY","CLOSE_SELL") for a,b in ((0,1),(1,5),(5,10),(10,20),(20,50))]
    with ProcessPoolExecutor(max_workers=2) as pool:
        while True:
            pending=[j for j in jobs if not name(j).exists()]
            if not pending:break
            ready=[j for j in pending if (root/j[1]/str(j[2])/"journal"/f"{j[-1]:04d}.json").exists()]
            if ready:list(pool.map(inspect,ready))
            else:time.sleep(60)
