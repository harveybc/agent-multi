"""Pack the two repaired channels only; the strict worker verifies the entire resulting tensor."""
from pathlib import Path
import shutil
import sys
import numpy as np
import pandas as pd
from app.frozen_recipe_inputs import FrozenRecipeInputs
from tools.role633_strict import PINS,key
from tools.role620_h4_manifest import ROOT,FIT,MON,checked,read,file_sha,digest


def prepare(out,base,clock):
    data=base/"data";wp=ROOT/"docs/work_plan"
    imp=wp/"637_restore_availability/IMPACT.json"
    checked(clock/"IMPACT.json",file_sha(imp));ref=read(imp)
    checked(clock/"SELECTED61.parquet",ref["panel_sha256"]);rec=read(clock/"recipe.json")
    if key(rec)!=ref["recipe"] or key(rec["scaler"])!=ref["new_scaler"]:raise ValueError("corrected recipe")
    for f,h in PINS.items():checked(data/f,h)
    support=read(data/"SUPPORT.json");checked(data/"H8.npz",support["original_h8_sha256"])
    tensor=FrozenRecipeInputs.from_frame(rec,pd.read_parquet(clock/"SELECTED61.parquet").rename_axis("timestamp").reset_index())
    with np.load(data/"mask.npz") as m,np.load(data/"H8.npz") as z:
        np.testing.assert_array_equal(m["time"],z["time"])
        keep=~m["affected"];t=m["time"][keep];i=tensor.row_ts_ns.searchsorted(t)
        np.testing.assert_array_equal(t,tensor.row_ts_ns[i])
        np.testing.assert_array_equal(z["slots"][keep],tensor.slot_ts_ns[i]);x=tensor.windows[i]
    for n,b in (("prefix",t<FIT),("common",(t>=FIT)&(t<MON)),("monitor",t>=MON)):
        if digest(x[b])!=ref["stats"][n]["candidate_sha256"]:raise ValueError("tensor seal")
    idx=[rec["list"]["columns"].index(c) for c in ref["columns"]]
    np.savez_compressed(out/"patch.npz",channels=x[:,:,idx],time=t)
    for src,dst in ((imp,"impact.json"),(clock/"recipe.json","recipe.json"),
            (wp/"634_strict_account_selector/RESULT.json","old_books.json"),
            (wp/"633_strict_contract/ACCEPT.json","accept.json")):
        shutil.copyfile(src,out/dst)

if __name__=="__main__":prepare(*map(Path,sys.argv[1:]))
