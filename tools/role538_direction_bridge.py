"""Post-decision attribution; never reconstruct or tune a policy from outcomes."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]/"docs/work_plan"
SRC, OUT = ROOT/"537_consensus_open", ROOT/"538_direction_bridge"


def settle(v, side):
    m0, m1 = (v.a0+v.b0)/2, (v.a1+v.b1)/2
    diff = np.select([side==1,side==-1],[v.b1-v.a0,v.b0-v.a1])
    gross = 10000*side*(m1-m0)/m1
    mid_settled = 10000*diff/m1
    executable = 10000*diff/np.where(diff>=0,v.a1,v.b1)
    # Positive values in the three charge columns are deductions.
    fee = .8*(side!=0).astype(float)
    return pd.DataFrame(dict(gross=gross,spread=gross-mid_settled,conversion=mid_settled-executable,
                             before_fee=executable,fee=fee,net=executable-fee),index=v.index)


def detail(data):
    for name, digest in [
        ("slots.csv","1f487696cd09d38a51ed03322a5ff7ca52e657aaf89d935aa6181efba32f4176"),
        ("signals.csv","1944bd2277e60e99302143942cf84ffcd777b7c0b2275767852843a0aa0a43e4"),
        ("result.json","738817dfd6bf93e7a3d616eee9b8dc1dcb90c6981e67e5f9e7d0a14af28bea09")]:
        assert hashlib.sha256((SRC/name).read_bytes()).hexdigest()==digest
    v = pd.read_csv(SRC/"slots.csv",float_precision="round_trip")
    sig = pd.read_csv(SRC/"signals.csv").query("calendar and input_ok")
    assert len(v)==103 and v.t.is_unique
    np.testing.assert_array_equal(v[["t","intent"]],sig[["t","intent"]])
    manifest = json.loads((ROOT/"508_corrected_clock/bundle.json").read_text())
    assert hashlib.sha256(data.read_bytes()).hexdigest()==next(
        a["file_sha256"] for a in manifest["assets"] if a["asset"]=="usdjpy")
    with np.load(data) as d:
        ix = pd.Index(d["ts"]).get_indexer(v.t.to_numpy()*10**9)
        assert (ix>=0).all() and d["input_ok"][ix].all()
        v["seasonal"] = np.where(d["valid"][ix],d["y"].reshape(-1)[ix],np.nan)
    v["season_side"] = np.sign(v.seasonal)
    v["market_side"] = np.sign((v.a1+v.b1)-(v.a0+v.b0))
    book = settle(v,v.side)
    np.testing.assert_allclose(book[["gross","net"]],v[["gross","net"]],rtol=0,atol=1e-10)
    seasonal = settle(v,v.season_side.fillna(0))
    for k in book:
        v[k] = book[k]
    v["oracle_net"] = seasonal.net.where((v.side!=0)&v.season_side.notna())
    return v


def metrics(g):
    a = g[g.season_side.notna()]
    o = a[a.season_side!=0]
    hit,miss = g.gross>0,g.gross<0
    return dict(n=len(g),labels=len(a),nonzero_labels=len(o),order_season=int((a.side*a.season_side>0).sum()),
        season_market=int((a.season_side*a.market_side>0).sum()),mid_hits=int(hit.sum()),
        mid_ties=int((g.market_side==0).sum()),exec_hits=int((g.before_fee>0).sum()),
        net_hits=int((g.net>0).sum()),net4_hits=int((g.before_fee>4).sum()),
        positive_to_nonpositive=int((hit&(g.net<=0)).sum()),
        sum_winners=g.gross[hit].sum(),sum_losers=g.gross[miss].sum(),
        avg_winner=g.gross[hit].mean(),avg_loser=g.gross[miss].mean(),
        **{k:g[k].sum() for k in ["gross","spread","conversion","before_fee","fee","net"]},
        net4=g.before_fee.sum()-4*len(g),breakeven_fee_bp=g.before_fee.mean(),
        cost_fraction=(g.gross.sum()-g.net.sum())/g.gross.sum() if g.gross.sum()>0 else np.nan,
        oracle_net=a.oracle_net.sum(),actual_net_on_labels=a.net.sum())


def control(v):
    rng = np.random.default_rng(538)
    hits,net = np.zeros(4096,int),np.zeros(4096)
    for _,g in v.groupby(["half","day"]):
        assert g.seconds.nunique()==1
        side = rng.permuted(np.tile(g.side,(len(hits),1)),axis=1)
        hits += (side*g.market_side.to_numpy()>0).sum(axis=1)
        net += np.where(side>0,g.buy.to_numpy(),g.sell.to_numpy()).sum(axis=1)
    return pd.DataFrame(dict(hits=hits,net=net))


def run():
    v = detail(Path.home()/".local/share/agent-multi/datasets/option3-clock-v2-508/usdjpy.npz")
    v.to_csv(OUT/"attribution.csv",index=False)
    tr = v[v.side!=0]
    nop = v[v.side==0]
    rows = {k:metrics(g) for k,g in [("year",tr),("H1",tr[tr.half==1]),("H2",tr[tr.half==2]),
        ("BUY",tr[tr.side==1]),("SELL",tr[tr.side==-1])]}
    receipt = json.loads((SRC/"result.json").read_text())
    for k,ref in [("year",receipt["total"]),("H1",receipt["halves"]["1"]),("H2",receipt["halves"]["2"])]:
        np.testing.assert_allclose([rows[k][x] for x in ["gross","net","net4"]],
                                   [ref[x] for x in ["gross","net","net_4bp"]],rtol=0,atol=1e-9)
    pd.DataFrame(rows).T.to_csv(OUT/"summary.csv",index_label="sample")
    null = control(tr)
    ref = {k:dict(observed=float(ob),median=float(null[k].median()),p95=float(null[k].quantile(.95)),
           ge=int((null[k]>=ob-1e-10).sum()),draws=len(null)) for k,ob in
           [("hits",rows["year"]["mid_hits"]),("net",rows["year"]["net"])]}
    ref["nop"] = dict(n=len(nop),labels=int(nop.seasonal.notna().sum()),
                      season_market=int((nop.season_side*nop.market_side>0).sum()))
    (OUT/"control.json").write_text(json.dumps(ref,indent=2)+"\n")


if __name__=="__main__":
    run()
