"""Retrain the unmodified strict panel through the same E0 -> E1 checkpoint path."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
from tools.role633_strict import contract,Witness
from tools.role622_restart import run,same
from tools.role620_h4_manifest import read,checked


def control(out,base,role):
    for y in (4,8):
        old=base/"results"/role/str(y);ident,arrays=contract(base/"data",y,role,7)
        expected=read(out/"old_books.json")["books"][str(y)]["strict"]["quartet"][role]["checkpoint"]
        checked(old/"reference.pt",expected)
        args=SimpleNamespace(source=base/"data",role=role,fixture=False,real_cuda=True,
                expect_gpu=torch.cuda.get_device_name(),mode="reference",anchor=None)
        folder=out/"results"/role/str(y)
        for e in (0,1):
            args.out=folder/str(e);args.out.mkdir(parents=True)
            args.timeline=folder/"0" if e else None;args.technical_epoch=e;args.initial_eval=not e
            run(args,load_arrays=lambda *_:arrays,binding=ident,witness=Witness() if e else None)
        state=lambda p:torch.load(p/"reference.pt",map_location="cpu",weights_only=True)["state"]
        if not same(state(old),state(args.out)):raise ValueError("original full trained state not reproduced")
        a,b=(read(p/"reference.json") for p in (old,args.out))
        for k in ("rows","executed_batches","unique_rows_visited","score_hash","order_hash","lr"):
            if a[k]!=b[k]:raise ValueError(f"different control: {k}")
        (folder/"CONTROL.json").write_text(json.dumps(dict(role=role,years=y,checkpoint=expected,score_hash=b["score_hash"],
            steps=b["executed_batches"],visits=b["unique_rows_visited"],full_state_identical=True))+"\n")

if __name__=="__main__":control(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
