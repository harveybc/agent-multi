"""Destructive-input controls in isolated directories, never in the source bank."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tools.role633_strict import ROLES,contract,read,run


def refuse(f,reason):
    with patch.object(torch.optim.AdamW,"step",side_effect=AssertionError("optimizer ran before refusal")) as step:
        try: f()
        except ValueError as exc:
            if reason not in str(exc): raise
        else: raise ValueError("bad input accepted")
        step.assert_not_called()
    return dict(error=reason,optimizer_steps=0)


def audit(root,base):
    src=root/"data";results=[];controls={}
    for role in ROLES:
        for y in (4,8):
            folder=root/"results"/role/str(y)
            a,b=[read(folder/(k+"-binding.json")) for k in ("reference","resume")]
            r=read(folder/"reference.json");w=read(folder/"wiring.json")
            if (a["contract"]!=b["contract"] or a["contract"]["role"]!=role or a["contract"]["years"]!=y
                or r["unique_rows_visited"]!=a["train_rows"] or a["epoch_batches"]!=a["executed_batches"]
                or b["executed_batches"]!=5 or a["score_hash"]!=b["score_hash"] or not w["group_gradient_delta_l2"]):
                raise ValueError("incomplete strict witness")
            results.append(dict(**a,gpu=r["device"],raw_gradient_groups=len(w["group_gradient_delta_l2"]),
                                init=w["initial"],resume_steps=b["executed_batches"]))
    for k in range(0,len(results),2):
        if results[k]["init"]!=results[k+1]["init"]: raise ValueError("unpaired starts")
    with TemporaryDirectory() as tmp:
        temp=Path(tmp)
        for p in src.iterdir():
            if p.name!="strict-labels": (temp/p.name).symlink_to(p)
        labels=temp/"strict-labels";labels.mkdir()
        for p in (src/"strict-labels").iterdir(): (labels/p.name).symlink_to(p)
        def load(): return contract(temp,4,"OPEN_BUY",7)
        name="2023-h3.npz";(labels/name).unlink();(labels/name).symlink_to(base/"data/labels"/name)
        controls["mixed_label_file"]=refuse(load,"source hash mismatch")
        (labels/name).unlink();(labels/name).symlink_to(src/"strict-labels"/name)
        q=temp/"common-closures.json";q.unlink();q.symlink_to(src/"prefix-closures.json")
        controls["mixed_calendar"]=refuse(load,"source hash mismatch")
        q.unlink();q.symlink_to(src/"common-closures.json")
        ident,arrays=load()
        folder=root/"results/OPEN_BUY/4"
        st=torch.load(folder/"anchor.pt",weights_only=True,map_location="cpu")
        a=SimpleNamespace(role="OPEN_BUY",fixture=False,out=temp,source=src,mode="resume")
        for case,other in (("legacy",None),("wrong_clock",dict(ident,clock="unrestricted")),
                           ("wrong_seed",dict(ident,seed=19)),("wrong_history",dict(ident,years=8))):
            alt=st.copy()
            if other is None: alt.pop("input_contract")
            else: alt["input_contract"]=other
            torch.save(alt,temp/"anchor.pt")
            controls[case]=refuse(lambda:run(a,load_arrays=lambda *_:arrays,binding=ident),"input contract mismatch")
    return dict(scope="technical binding test, not B0; no weekly dispatch",results=results,refusals=controls)


if __name__=="__main__":
    root,base=map(Path,sys.argv[1:])
    (root/"ACCEPT.json").write_text(json.dumps(audit(root,base),indent=2,allow_nan=False)+"\n")
