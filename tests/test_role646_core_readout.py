from pathlib import Path
import numpy as np
import pytest
import torch
from tools.role620_h4_manifest import read
from tools.role646_geometry import score
from tools.role646_model import build


def test_geometry_does_not_learn_monitor_labels():
    rng=np.random.default_rng(646)
    h=np.tile(np.arange(4),200);g=rng.normal(size=(len(h),3))
    fit=(np.arange(len(h)),h,g,g[:,0])
    x=score(fit,fit);y=score(fit,(*fit[:3],-g[:,0]))
    assert x["cuts"]==y["cuts"] and x["positives"]==y["positives"]
    assert x["results"]["monitor"]["geometry"]["bce"]<y["results"]["monitor"]["geometry"]["bce"]


@pytest.mark.parametrize("role",["OPEN_BUY","CLOSE_SELL"])
def test_native_initial_equivalence_and_backprop(role):
    d=Path("/var/tmp/role633.strict-01/data")
    if not d.exists():pytest.skip("native H4 data required")
    torch.set_num_threads(1)
    rec=read(Path("/var/tmp/role638.dst-01/recipe.json"))
    arch=read(d/"MODEL_CONFIG.json")["architecture"].copy();arch.pop("head_width")
    x=torch.randn(12,13,61);geom=torch.rand(12,3);h=torch.arange(12)%4
    outputs=[]
    for arm in ("last","window"):
        torch.manual_seed(123);enc,head=build(rec,arch,role,arm)
        assert not list(enc.core.parameters()) and not list(enc.post_fusion.parameters())
        assert sum(p.numel() for p in enc.branches.parameters())==16728
        assert sum(p.numel() for p in enc.fusion.parameters())==2832
        pred=head(enc({"features":x}),h,geom)
        outputs.append(pred.detach())
        pred.square().mean().backward()
        for part in [*enc.branches,enc.fusion,head]:
            assert sum(p.grad.abs().sum() for p in part.parameters())>0
        if arm=="window":
            w=head.net.weight.reshape(-1,16,13)
            assert not w[:,:,:-1].count_nonzero()
            assert head.net.weight.grad.reshape(-1,16,13)[:,:,:-1].abs().sum()>0
    torch.testing.assert_close(*outputs,rtol=1e-6,atol=1e-6)
