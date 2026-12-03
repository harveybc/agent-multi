"""Exact fixed-encoder inputs, preserving train/eval modes and batch shapes."""
import json
import numpy as np
import torch


@torch.no_grad()
def readout(net, z, a):
    net.eval()
    return torch.cat([net.head(b).flatten() for b in z.split(256)]).double()*a.meta["target_std"]+a.meta["target_mean"]


@torch.no_grad()
def fixed_cache(net, x, v, a, seed):
    from tools.role532_paired_e2e import predict
    def encode(b):
        return net.enc({"features":b})/net.scale
    net.train()
    assert all(not p.requires_grad for p in net.enc.parameters())
    assert not any(isinstance(m,torch.nn.Dropout) and m.p!=0 for m in net.enc.modules())
    assert not any(isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for m in net.enc.modules())
    sizes={256,len(x)%256}-{0}
    banks={}
    for size in sizes:
        parts=[]
        for b in x.split(size):
            batch=b if len(b)==size else torch.cat([b,x[:size-len(b)]])
            parts.append(encode(batch)[:len(b)])
        banks[size]=torch.cat(parts)
    order=np.random.default_rng([seed,1]).permutation(len(x))
    exact=all(torch.equal(encode(x[idx]),banks[len(idx)][idx]) for idx in
              torch.as_tensor(order,device=x.device).split(256))
    net.eval()
    z,w=(torch.cat([encode(b) for b in xx.split(256)]) for xx in (x,v))
    exact=exact and torch.equal(readout(net,z,a),predict(net,x,a)) and torch.equal(readout(net,w,a),predict(net,v,a))
    (a.out/f"{seed}_fixed/cache.json").write_text(json.dumps({"exact":exact,"training_rows":len(x),
                "monitor_rows":len(v),"batch_sizes":sorted(sizes)})+"\n")
    return (banks,z,w) if exact else None
