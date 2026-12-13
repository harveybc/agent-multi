from pathlib import Path
import pytest
import torch
from tools.role620_h4_manifest import read
from tools.role648_model import build,GROUPS


@pytest.mark.parametrize("role",["CLOSE_BUY","OPEN_SELL"])
def test_function_match_gradients_and_prefix(role):
    config=Path("/var/tmp/role633.strict-01/data/MODEL_CONFIG.json")
    if not config.exists():pytest.skip("requires sealed H4 recipe")
    arch=read(config)["architecture"].copy();arch.pop("head_width")
    rec=read(Path("/var/tmp/role638.dst-01/recipe.json"))
    torch.set_num_threads(1)
    torch.manual_seed(7);cp,ch=build(rec,arch,role,"point")
    torch.manual_seed(7);ep,eh=build(rec,arch,role,"causal")
    orig=dict(cp.named_parameters());mod=dict(ep.named_parameters())
    for name,value in orig.items():assert torch.equal(value,mod[name])
    for a,b in zip(ch.parameters(),eh.parameters(),strict=True):assert torch.equal(a,b)
    extra={n:p for n,p in mod.items() if n not in orig}
    assert len(extra)==3 and sum(p.numel() for p in extra.values())==128
    x=torch.randn(16,13,61);geom=torch.rand(16,3);h=torch.arange(16)%4
    a=ch(cp({"features":x}),h,geom);b=eh(ep({"features":x}),h,geom)
    assert torch.equal(a,b)
    b.square().mean().backward()
    for p in extra.values():
        assert all(p.grad.abs().sum((0,1))>0)
    with torch.no_grad():
        for p in extra.values():p.fill_(.1)
        g=rec["representation"]["resolved"]
        for i,(name,cols) in enumerate(zip(g["names"],g["indices"])):
            if name not in GROUPS:continue
            orig=x[:,:,cols].transpose(1,2).contiguous()
            branch=ep.branches[i]
            for pos in (-2,-3):
                alt=orig.clone();alt[:,0,pos]+=1
                assert not torch.equal(branch(alt)[:,:,-1],branch(orig)[:,:,-1])
            alt=orig.clone();alt[:,:,7:]+=10
            assert torch.equal(branch(alt)[:,:,:7],branch(orig)[:,:,:7])
