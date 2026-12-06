import numpy as np
import pandas as pd

from tools.role578_sequence import attach, fit_blocks, permute, score
from tools.role580_sequence_controls import matched_inventory, placebo
from tools.role582_donor_partition import classify


def test_shuffle_changes_order_not_candles_direction_or_truncated_tail():
    legs=[np.full((1+i%4,8),(-1)**i*(1+i)) for i in range(42)]
    groups=[legs[i:i+3] for i in range(0,len(legs),3)]
    for mode in ("triplets","legs"):
        out=permute(groups,mode,578)
        assert list(map(id,out[:3]+out[-3:]))==list(map(id,legs[:3]+legs[-3:]))
        assert sorted(map(id,out))==sorted(map(id,legs))
        assert any(a is not b for a,b in zip(out,legs))
        assert all(a[-1,3]*b[-1,3]>0 for a,b in zip(out,legs))


def test_condition_only_uses_past_and_rejects_missing_support():
    ix=pd.DataFrame(dict(row=[6,7],hour=[4,5],past=[True,True]))
    mid=np.exp(np.arange(15.)*.001)
    actual=attach(ix,mid)
    mid[8:]*=1.03
    changed=attach(ix,mid)
    np.testing.assert_array_equal(actual.vol,changed.vol)
    assert (actual.move!=changed.move).all()
    scores,c=score(actual,{"same":actual,"partial":actual.assign(vol=[np.nan,actual.vol[1]])},[5,15])
    assert c==dict(past=2,scored=1,cells=1)
    assert scores["same"]["by_hour_vol"]==0


def test_retrospective_block_never_spans_clock_gap():
    idx=pd.date_range("2019",periods=48,freq="2h",tz="UTC")
    q=pd.DataFrame(np.tile((100+np.arange(48)%2)[:,None],(1,8)),index=idx)
    ids,n=fit_blocks(q,.001)
    assert n==0 and (ids==-1).all()


def test_equal_inventory_per_hour_without_replacement():
    rows=pd.DataFrame(dict(hour=[1,2,1,2,1,1],move=np.arange(6)))
    subset=rows.iloc[[0,4,1]]
    sampled=matched_inventory(rows,subset,580)
    assert len(sampled)==3 and sampled.index.is_unique
    assert sorted(sampled.hour)==[1,1,2]


def test_clock_placebo_preserves_each_cell_and_each_donor():
    drawn=pd.DataFrame(dict(move=np.arange(60),vol=np.tile([1.,4.,7.],20)))
    past=np.arange(60)%2==0
    shuffled=placebo(drawn,past,[2,5],581)
    assert (drawn.move!=shuffled.move).any()
    for flag in (True,False):
        assert set(drawn.move[past==flag])==set(shuffled.move[past==flag])


def test_partition_uses_all_seven_bars():
    ids=np.repeat([-1,0,1],7)
    assert classify(ids,np.array([0,1,7,8])).tolist()==["uncovered","partial","inside","crossing"]
