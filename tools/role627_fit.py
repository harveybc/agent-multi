"""Three missing cells of a paired, non-governing post-epoch-40 factorial."""
import sys
from pathlib import Path
from types import SimpleNamespace
from tools.role625_barrier import checksum
from tools.role622_restart import read,run

CELLS={"late_high":(40,.0003),"late_low":(40,.0003/5),"early_high":(4,.0003)}


def fit(src,base,out,role,card):
    grant=read(base/"grant-41.json")
    timeline=base/"e40"/role
    anchor=base/"e4"/role
    for path,key in ((anchor,"weights"),(timeline,"timeline")):
        if checksum(path/"reference.pt")!=grant[key][role]: raise ValueError("snapshot drift")
    for cell,(origin,lr) in CELLS.items():
        dest=out/cell/role
        dest.mkdir(parents=True,exist_ok=False)
        run(SimpleNamespace(source=src,out=dest,role=role,fixture=False,real_cuda=True,
                            expect_gpu=card,mode="reference",technical_epoch=41,late_witness=True,
                            timeline=timeline,anchor=anchor if origin==4 else None,anchor_epoch=4,
                            factorial_lr=lr))


if __name__=="__main__":
    src,base,out,role,card=sys.argv[1:]
    fit(Path(src),Path(base),Path(out),role,card)
