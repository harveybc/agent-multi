import torch
from tools.role649_capacity import Core,WIDTH


def test_matched_identity_then_causal_learning():
    torch.set_num_threads(1)
    for width in WIDTH.values():
        torch.manual_seed(7);m=Core(width)
        x=torch.randn(8,16,13,requires_grad=True)
        assert torch.equal(m(x),x)
        opt=torch.optim.AdamW(m.parameters(),lr=.0003)
        for _ in range(2):
            opt.zero_grad();m(x).square().mean().backward();opt.step()
        assert all(p.grad.abs().sum()>0 for p in m.parameters())
        alt=x.detach().clone();alt[:,:,5:]+=2
        assert torch.equal(m(alt)[:,:,:5],m(x)[:,:,:5])
        alt=x.detach().clone();alt[:,:,-3]+=2
        assert not torch.equal(m(alt)[:,:,-1],m(x)[:,:,-1])
