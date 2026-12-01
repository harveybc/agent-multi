"""Check selection-mask equivalence of the 512 encoder, not trading returns."""
import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch

from tools.role509_refit import sha


def transfer(parent, small, full_groups, kept_groups):
    """Export whole branches; their zero-input contribution precedes the nonlinearity."""
    if parent.context is not None or small.context is not None:
        raise ValueError("unsupported long context")
    conv = parent.fusion.conv
    if conv.kernel_size != (1,) or conv.groups != 1:
        raise ValueError("pointwise fusion required")
    width = [cfg["width"] for cfg in parent.resolved_architecture["groups"]]
    edges = np.cumsum([0]+width)
    indices = [full_groups.index(g) for g in kept_groups]
    if len(set(indices)) != len(indices):
        raise ValueError("repeated branch")
    chans = np.concatenate([np.arange(edges[i],edges[i+1]) for i in indices])
    with torch.no_grad():
        for dst, i in zip(small.branches,indices,strict=True):
            dst.load_state_dict(parent.branches[i].state_dict())
        small.core.load_state_dict(parent.core.state_dict())
        small.post_fusion.load_state_dict(parent.post_fusion.state_dict())
        small.fusion.conv.weight.copy_(conv.weight[:,chans])
        small.fusion.conv.bias.copy_(conv.bias)
        offset = conv.weight.new_zeros(conv.out_channels,parent.shape[0])
        if hasattr(parent,"fixed_fusion_offset"):
            offset += parent.fixed_fusion_offset
        for i, group in enumerate(full_groups):
            if i not in indices:
                zero = conv.weight.new_zeros(1,len(group),parent.shape[0])
                constant = parent.branches[i](zero)[0]
                offset += conv.weight[:,edges[i]:edges[i+1],0] @ constant
        small.register_buffer("fixed_fusion_offset",offset)
    return small


def run(src, data, jobs, models, out):
    sys.path.insert(0,str(src))
    import train_option3_select as opt
    import train_phase2_step3 as step

    torch.set_num_threads(2)
    cfg=json.loads((jobs/"usdjpy/run.json").read_text())
    mask=json.loads((models/"mask.json").read_text())
    pt=models/"prep/champion.pt"
    assert sha(pt)==mask["checkpoint"] and sha(data)==mask["dataset"]==cfg["npz"]
    assert sha(models/"recipe.json")==mask["recipe"]
    for name,digest in mask["sources"].items():
        assert sha(src/name)==digest
    ck=torch.load(pt,map_location="cpu",weights_only=False)
    rec=ck["record"]
    assert not ck["encoder"] and rec["encoder_lr"]==0
    plan=opt.load_plan(src/"OPTION3_SELECT_PLAN.md")
    asset=opt.load_asset(data,plan)
    full=opt.make_recipe("usdjpy",asset["groups"],plan)
    sub=json.loads((models/"recipe.json").read_text())
    assert opt.subset_recipe(full,mask["columns"])==sub
    def encoder(recipe):
        model=step.build_model(recipe,cfg["effective"],seed=7,device="cpu")
        with model.loss.actor_network_params.to_module(model.actor):
            return copy.deepcopy(model.actor_net.encoder).eval()
    parent, fresh=encoder(full),encoder(sub)
    def groups(recipe):
        names=recipe["list"]["columns"]
        return [[names[i] for i in g] for g in recipe["representation"]["resolved"]["indices"]]
    small=transfer(parent,copy.deepcopy(fresh),groups(full),groups(sub))
    out.mkdir(parents=True,exist_ok=True)
    saved=out/"encoder66.pt"
    torch.save(small.state_dict(),saved)
    restored=copy.deepcopy(fresh)
    restored.register_buffer("fixed_fusion_offset",torch.zeros_like(small.fixed_fusion_offset))
    restored.load_state_dict(torch.load(saved,map_location="cpu",weights_only=True),strict=True)
    no_offset=copy.deepcopy(restored)
    no_offset.fixed_fusion_offset.zero_()
    head=torch.nn.Linear(parent.features_dim,1)
    head.load_state_dict(ck["head"])
    def emb(enc,x):
        return torch.cat([enc({"features":b}) for b in torch.split(torch.from_numpy(x),256)])
    def pred(z):
        return (head(z/rec["embedding_scale"]).numpy().ravel().astype(float)
                *rec["target_std"][0]+rec["target_mean"][0])
    idx=[asset["names"].index(n) for n in mask["columns"]]
    results={}
    with torch.no_grad():
        for label in ["early_stop","family_selection"]:
            span=mask["spans"][label]
            times=asset["ts"]
            ix=np.flatnonzero(asset["valid"]&(times>=span["first_ns"])&(times<=span["last_ns"]))
            assert len(ix)==span["n"]
            x=asset["windows"][ix]; y=asset["y"][ix,0].astype(float)
            masked=x.copy();masked[:,:,np.setdiff1d(np.arange(x.shape[2]),idx)]=0
            zs=emb(parent,masked); ps=pred(zs)
            zf=emb(fresh,x[:,:,idx]); zc=emb(restored,x[:,:,idx])
            pc=pred(zc);pf=pred(zf)
            p0=pred(emb(no_offset,x[:,:,idx]))
            torch.testing.assert_close(zc,zs,rtol=0,atol=2e-6)
            np.testing.assert_allclose(pc,ps,rtol=0,atol=2e-6)
            full_mae=float(abs(pred(emb(parent,x))-y).mean())
            if label=="early_stop":
                np.testing.assert_allclose(full_mae,rec["champion_val_mae"],rtol=0,atol=2e-6)
            results[label]=dict(rows=len(ix),naive_mae=float(abs(y).mean()),full_mae=full_mae,
                masked_mae=float(abs(ps-y).mean()),fresh_mae=float(abs(pf-y).mean()),
                exported_mae=float(abs(pc-y).mean()),fresh_embedding_max=float(abs(zf-zs).max()),
                fresh_prediction_max=float(abs(pf-ps).max()),export_embedding_max=float(abs(zc-zs).max()),
                no_offset_mae=float(abs(p0-y).mean()),no_offset_prediction_max=float(abs(p0-ps).max()),
                export_prediction_max=float(abs(pc-ps).max()))
    results.update(encoder_sha256=sha(saved),mask_sha256=sha(models/"mask.json"),
                   recipe_sha256=mask["recipe"],head_source_sha256=sha(pt),offset_max=float(small.fixed_fusion_offset.abs().max()))
    (out/"result.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("src","data","jobs","models","out"):
        p.add_argument(name,type=lambda s:Path(s).resolve())
    run(**vars(p.parse_args()))
