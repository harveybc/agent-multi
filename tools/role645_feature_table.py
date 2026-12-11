"""Export the actual training-panel resolutions. Does not inspect monitor or performance."""
import csv
from pathlib import Path
import sys

import numpy as np
from tools.role620_h4_manifest import MON, checked, read


def export(panel, out):
    m=read(panel/"manifest.json")
    checked(panel/"time.npy",m["clock"])
    n=np.searchsorted(np.load(panel/"time.npy"),MON)
    data={}
    for a,spec in m["arms"].items():
        p=panel/(a+".npy");checked(p,spec["file"]);data[a]=np.load(p,mmap_mode="r")[:n]
    cfg=m["config"]
    with out.open("x") as f:
        table=csv.writer(f);table.writerow(["input","arm","levels_limit","unique_FIT","FIT_MAE_in_input_units"])
        for i,name in enumerate(cfg["columns"]):
            control=data["A"][:,:,i]
            for a in "ABC":
                x=data[a][:,:,i];original=a=="A" or name not in cfg["books"]
                levels=None if original else 256 if a=="B" or name in cfg["high"] else 16
                k=len(np.unique(x))
                if levels is None:np.testing.assert_array_equal(control,x)
                elif k>levels:raise ValueError((name,a,k,levels))
                table.writerow([name,a,levels if levels else "original",k,
                                float(np.mean(np.abs(x.astype(float)-control)))])


if __name__=="__main__":export(Path(sys.argv[1]),Path(sys.argv[2]))
