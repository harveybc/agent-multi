import numpy as np
import pandas as pd
from tools.role554_causal_exit import choose,selected,splits


def test_first_exit_only_and_abstention():
    df=pd.DataFrame(dict(year=2020,entry=[2,2,4],delta=[-5.,100.,-10.]))
    p=np.array([.91,.99,.91])
    assert selected(df,p,.9).delta.sum()==-15
    assert choose(df,p)==.95
    assert choose(df.iloc[[0]],p[[0]])>1


def test_split_purges_entire_position_at_boundary():
    time=lambda s: pd.Timestamp(s,tz="UTC").value
    df=pd.DataFrame(dict(opened=list(map(time,["2020-08","2020-09","2020-11","2020-12","2021-01"])),
        settled=list(map(time,["2020-09","2020-10","2020-12","2021-01","2021-02"])),
        year=[2020,2020,2020,2020,2021]))
    assert [f.index.tolist() for f in splits(df,2021)]==[[0],[2],[4]]
