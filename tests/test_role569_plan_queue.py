import pytest

from tools.role569_plan_queue import dispatch, validate


def test_rejection_is_local_and_receipts_survive_restart(tmp_path):
    calls=[]
    jobs=[dict(id="a"),dict(id="b",requires={"a":"promoted"}),dict(id="c",after=["a"]),
          dict(id="d",requires={"c":"ok"})]
    def run(job):
        calls.append(job["id"])
        return "stop_no_promotion" if job["id"]=="a" else "ok"
    dispatch(jobs,tmp_path,run)
    dispatch(jobs,tmp_path,run)
    assert calls==["a","c","d"]


def test_failure_does_not_stop_independent_job(tmp_path):
    calls=[]
    def run(job):
        calls.append(job["id"])
        if job["id"]=="a":
            raise ValueError("bad source")
        return "ok"
    jobs=[dict(id="a"),dict(id="b",after=["a"]),dict(id="c")]
    state=dispatch(jobs,tmp_path,run)
    assert calls==["a","c"] and state["a"]["status"]=="failed" and "b" not in state


@pytest.mark.parametrize("jobs",[[dict(id="a",after=["a"])],[dict(id="a"),dict(id="a")]])
def test_reject_invalid_graph(jobs):
    with pytest.raises(ValueError):
        validate(jobs)
