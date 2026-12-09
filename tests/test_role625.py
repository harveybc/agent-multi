import json
import pytest
from tools.role625_barrier import ROLES, checksum, instruction


def test_worker_needs_complete_matching_quartet_and_own_snapshot(tmp_path):
    role=ROLES[0]
    with pytest.raises(FileNotFoundError): instruction(tmp_path,1,role)
    p=tmp_path/"e0"/role
    p.mkdir(parents=True)
    (p/"reference.pt").write_bytes(b"weights")
    hashes=dict.fromkeys(ROLES,checksum(p/"reference.pt"))
    r=tmp_path/"result-0.json"
    r.write_text(json.dumps(dict(epoch=0,books=[{},{}],workers={k:dict(snapshot_sha256=v) for k,v in hashes.items()})))
    gate=dict(run=tmp_path.name,next=1,previous_book_digest=checksum(r),event="start",lr=.0003,parents=hashes)
    g=tmp_path/"decision-1.json"
    g.write_text(json.dumps(dict(gate,parents={role:hashes[role]})))
    with pytest.raises(ValueError,match="barrier"): instruction(tmp_path,1,role)
    g.write_text(json.dumps(gate))
    assert instruction(tmp_path,1,role)==p
    (p/"reference.pt").write_bytes(b"other")
    with pytest.raises(ValueError,match="checkpoint changed"): instruction(tmp_path,1,role)
    r.write_text("{}")
    with pytest.raises(ValueError,match="barrier"): instruction(tmp_path,1,role)


def test_cannot_dispatch_campaign(tmp_path):
    with pytest.raises(ValueError,match="scope"): instruction(tmp_path,4,ROLES[0])
