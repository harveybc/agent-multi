"""Technical H4 continuation only, never admits or dispatches a B0 seed."""
import sys
from pathlib import Path
from types import SimpleNamespace
from tools.role622_restart import run
from tools.role624_fixture import injected_event


if __name__=="__main__":
    source, first, dest, role, card=sys.argv[1:]
    first, dest=Path(first)/role, Path(dest)
    second=dest/"e2"/role
    action=injected_event()
    sources={1:first,2:second}
    for name,epoch,anchor,timeline in [("e2",2,None,first),("e3",3,None,second),
                                       ("rollback3",3,sources[action["snapshot_epoch"]],second)]:
        out=dest/name/role
        out.mkdir(parents=True,exist_ok=False)
        run(SimpleNamespace(source=Path(source),out=out,role=role,fixture=False,expect_gpu=card,
                            real_cuda=True,mode="reference",technical_epoch=epoch,
                            anchor=anchor,timeline=timeline,reduced_lr=action["lr"] if anchor else None))
