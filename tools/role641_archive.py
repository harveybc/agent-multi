"""Write the private review table and preserve independently verifiable run files."""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd


def archive(root, target):
    meta=json.loads((root/"COMPLETE.json").read_text())
    seg=json.loads((root/"SEGMENTS.json").read_text())
    parent=pd.read_csv(root/"parent120_coverage.csv")
    parent_support=json.loads((root/"parent120_support.json").read_text())
    if (len(parent)!=120 or parent.column.nunique()!=120 or
        {k:v["expected"] for k,v in parent_support["periods"].items()}!={"fit":22004,"monitor":5881}):
        raise ValueError("incomplete parent pool audit")
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    for name,expected in seg["files"].items():
        if sha(root/name)!=expected:
            raise ValueError("incomplete segment analysis")
    review=[]
    for info in meta["features"]:
        row=json.loads((root/f"f{info['index']:02}.json").read_text())
        arm=next((a for a in row["sweep"] if a["config"]==info["selected"]),None)
        for period,score in [("monitor_2024",row["monitor"])]+(
                [(f"fit_{2020+i}",v) for i,v in enumerate(arm["fit"])] if arm else []):
            review.append(dict(feature=info["feature"],mode=info["mode"],config=info["selected"],
                                period=period,**score))
    pd.DataFrame(review).to_csv(root/"review.csv",index=False)
    target.mkdir(parents=True,mode=0o700,exist_ok=True)
    dest=target/(root.name+"-with-parent")
    temp=target/(dest.name+".partial")
    if dest.exists():
        raise FileExistsError(dest)
    if (root/"FAILED").exists():
        raise ValueError("failed run")
    shutil.copytree(root,temp,ignore=shutil.ignore_patterns("__pycache__"))
    files={p.name:sha(p) for p in root.iterdir() if p.is_file()}
    if any(sha(temp/k)!=v for k,v in files.items()):
        raise ValueError("archive mismatch")
    (temp/"SHA256.json").write_text(json.dumps(files,sort_keys=True,indent=2)+"\n")
    temp.rename(dest)
    alias=target/(".latest-"+str(os.getpid()))
    alias.symlink_to(dest.name,target_is_directory=True)
    alias.replace(target/"latest")


if __name__=="__main__":
    archive(Path(sys.argv[1]),Path(sys.argv[2]))
