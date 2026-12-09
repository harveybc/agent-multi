"""Non-governing H4 boundary-recovery witness; only the first natural rollback."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from tools.role622_restart import ROLES, read, run, same, torch
from tools.role625_barrier import put, checksum


def worker(src,base,out,e,branch,role,card):
    grant_file=out/f"grant-{e}.json"
    g=read(grant_file)
    if g["next"]!=e or g["run"]!=out.name or not 4<=e<=101 or branch not in ("ref","e"):
        raise ValueError("out of scope")
    def parent(j,hashes):
        path=(base if j<=3 else out)/f"e{j}"/role
        if checksum(path/"reference.pt")!=hashes[role]: raise ValueError("unsealed snapshot")
        return path
    prev=parent(e-1,g["timeline"])
    anchor=parent(g["champion"],g["weights"]) if g["event"]=="restore_and_reduce" else None
    dest=out/f"{branch}{e}"/role
    dest.mkdir(parents=True,exist_ok=False)
    run(SimpleNamespace(source=src,out=dest,role=role,fixture=False,real_cuda=True,
                        expect_gpu=card,mode="reference",technical_epoch=e,initial_eval=False,
                        timeline=prev,anchor=anchor,anchor_epoch=g["champion"],reduced_lr=g["lr"],late_witness=True))
    w=read(dest/"reference.json")
    if w["lr"]!=g["lr"] or w["weights_from_epoch"]!=(g["champion"] if anchor else e-1):
        raise ValueError("wrong origin or LR")
    paired=(out/f"ref{e}"/role/"reference.pt")
    equal=False
    if branch=="e" and paired.exists():
        load=lambda f:torch.load(f,map_location="cpu",weights_only=True)
        a,b=load(paired),load(dest/"reference.pt")
        if a["pid"]==b["pid"] or not same(a["state"],b["state"]) or a["batches"]!=b["batches"]:
            raise ValueError("weights, Adam, RNG or cursor diverged after recovery")
        equal=True
    put(dest/"snapshot.json",dict(sha256=checksum(dest/"reference.pt"),grant=checksum(grant_file),
                                 same_reference_state=equal))


if __name__=="__main__":
    src,base,out,e,branch,role,card=sys.argv[1:]
    worker(Path(src),Path(base),Path(out),int(e),branch,role,card)
