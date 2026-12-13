"""Run the same worker protocol on one local and one SSH endpoint."""
from pathlib import Path
import subprocess as sp


class Device:
    def __init__(self,host=None):
        self.host=host

    def run(self,*args):
        cmd=list(args)
        if self.host:cmd=["ssh","-oBatchMode=yes","-oConnectTimeout=8",self.host,*cmd]
        return sp.check_output(cmd,text=True).strip()

    def path(self,p):
        return self.host+":"+str(p) if self.host else str(p)

    def gpu(self):
        lines=self.run("nvidia-smi","--query-gpu=name,uuid","--format=csv,noheader").splitlines()
        if len(lines)!=1:raise ValueError("expected one GPU on this endpoint")
        return lines[0].split(", ")

    def stage(self,root,files,remote,panel):
        self.run("mkdir","-m700","-p",remote+"/src",remote+"/panels")
        sp.run(["rsync","-a","--files-from=-",str(root)+"/",self.path(remote+"/src/")],
               input="\n".join(str(p.relative_to(root)) for p in files)+"\n",text=True,check=True)
        for f in ("A.npy","time.npy","manifest.json"):
            sp.run(["rsync","-a",str(Path(panel)/f),self.path(remote+"/panels/")],check=True)
