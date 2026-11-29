"""Read-only audit on the option-3 host: support upper bounds, not predictions."""
import json
from pathlib import Path
import sys
import numpy as np


def audit(root):
    result=[]
    hour=3600*10**9
    for asset in ['usdchf','usdjpy','nzdusd']:
        with np.load(root/(asset+'.npz'),allow_pickle=False) as ar:
            ts=ar['ts']; x=ar['windows']
            assert x.shape==(len(ts),13,114) and np.all(np.diff(ts)>0)
            input_ok=np.isfinite(x).all((1,2)) & (x!=0).any((1,2))
            input_ok[:24]=False
            input_ok[24:] &= ts[24:]-ts[:-24]==24*hour
            del x
            saved=ar['valid']; y6=ar['y'].reshape(-1)
        for h in (1,2,3,4,5,6,24,48):
            good=np.zeros(len(ts),bool)
            good[:-h]=input_ok[:-h] & (ts[h:]-ts[:-h]==h*hour)
            if h==6:
                np.testing.assert_array_equal(good & np.isfinite(y6),saved)
            counts={}
            for key,start,end in [('fit','2016','2023-07'),('monitor','2023-07','2024'),('hold','2024','2025')]:
                a,b=(np.datetime64(t,'ns').astype(np.int64) for t in (start,end))
                counts[key]=int((good & (ts>=a) & (ts+h*hour<b)).sum())
            result.append(dict(asset=asset,h=h,**counts,
                clock_meets_min=counts['fit']>=1575 and counts['monitor']>=200))
    return result


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
