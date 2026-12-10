"""Clock-only D3 witness: first two scheduled Mondays, no weekly training or PnL."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from tools.role620_h4_manifest import eligible,checked
from tools.role633_strict import PINS


def probe(path):
    checked(path,PINS["folds.csv"])
    with path.open() as f: rows=list(csv.DictReader(f))[:2]
    reports=[]
    for n,row in enumerate(rows):
        dates={k:pd.Timestamp(v,tz="UTC") for k,v in row.items() if k not in ("fold","external_block")}
        cutoff=dates["cutoff_utc_eval_start"]; mon=dates["cal_fit_end_monitor_start"]
        if cutoff.weekday()!=0 or dates["eval_end_exclusive"]!=cutoff+pd.Timedelta(days=7):
            raise ValueError("not a contiguous Monday week")
        if n and rows[n-1]["eval_end_exclusive"]!=row["cutoff_utc_eval_start"]: raise ValueError("overlap")
        for y in (4,8):
            start=dates[f"cal_fit_start_{y}y"]
            if start+pd.DateOffset(years=y)!=mon or dates[f"oper_fit_start_{y}y"]+pd.DateOffset(years=y)!=cutoff:
                raise ValueError("shortened history")
            for lo,hi in ((start,mon),(mon,cutoff)):
                a,b=lo.value,hi.value
                # Before origin, exact lower bound, maturity strictly before/on upper bound.
                take=eligible(np.array([a-1,a,b-3,b-3]),np.array([a,a,b-2,b-2]),
                              np.array([a+1,a+1,b-1,b]),a,b)
                np.testing.assert_array_equal(take,[False,True,True,False])
            reports.append(dict(fold=n+1,years=y,fit_from=str(start.date()),monitor_from=str(mon.date()),
                                cutoff=str(cutoff.date()),fit_days=(mon-start).days,
                                monitor_days=(cutoff-mon).days))
    return dict(scope="calendar and purge boundary fixtures; not F/W/C parity",rows=reports)


if __name__=="__main__":
    path,out=map(Path,sys.argv[1:])
    out.write_text(json.dumps(probe(path),indent=2)+"\n")
