import numpy as np
import pytest

from tools.role590_block_campaign import partition, select_branch
from tools.role569_plan_queue import dispatch, load_plan, QUEUE


def test_clock_partition_even_at_gap_and_short_tail():
    clock=np.r_[np.arange(10),30+np.arange(4)]*3600
    assert partition(clock,7)==[(0,7),(7,3),(10,4)]
    with pytest.raises(ValueError):
        partition(np.array([3600,0]),7)


def test_branch_requires_both_years_and_features():
    assert select_branch([[-.1,-.2],[-.2,-.1]],[-.1,0])=="replicate"
    assert select_branch([[-.1,0],[-.2,-.1]],[-.1,0])=="long_blocks"
    assert select_branch([[-.1,-.2],[-.2,-.1]],[-.1,.001])=="long_blocks"


def test_registered_campaign_cannot_silently_end_at_unowned_leaf(tmp_path):
    import json
    q=tmp_path/"queue.json"
    q.write_text('[{"campaign":"batch.json"}]')
    p=tmp_path/"batch.json"
    p.write_text(json.dumps(dict(terminal="report",jobs=[dict(id="a"),dict(id="report")])))
    with pytest.raises(ValueError,match="terminal"):
        load_plan(q)
    p.write_text(json.dumps(dict(terminal="report",jobs=[dict(id="a"),dict(id="report",report=True,after=["a"])])))
    assert [j["id"] for j in load_plan(q)]==["a","report"]


@pytest.mark.parametrize("verdict,chosen,omitted",[
    ("replicate","594-block-replication","595-block-duration"),
    ("long_blocks","595-block-duration","594-block-replication")])
def test_campaign_branches_and_reports_without_a_second_dispatch(tmp_path,verdict,chosen,omitted):
    jobs=[dict(id="589-tape-provenance")]+[j for j in load_plan(QUEUE) if 590<=int(j["id"][:3])<=596]
    calls=[]
    def worker(j):
        key=j["id"]
        calls.append(key)
        return {"589-tape-provenance":"provenance_only","590-block-2021":"generated",
                "591-block-2020":"generated","592-block-inputs":"verified","593-block-gate":verdict}.get(key,"closed")
    state=dispatch(jobs,tmp_path,worker)
    assert chosen in calls and calls[-1]=="596-block-report" and state[omitted]["status"]=="skipped"
    count=len(calls)
    dispatch(jobs,tmp_path,worker)
    assert len(calls)==count
