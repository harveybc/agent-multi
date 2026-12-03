import numpy as np
import pandas as pd
import torch

from tools.role539_target_pair import side
from tools.role543_neutral_start import ARMS, OUT, REF, SEEDS, data, sha


def test_replay_zero_and_restored_champions():
    f,z=data()
    y=f[["buy","sell"]].to_numpy()
    n=5600;mu=y[:n].mean(0);sd=y[:n].std(0)
    checked=pd.read_csv(OUT/"champions.csv").set_index(["start","seed"])
    x=torch.from_numpy(z[n:])
    losses=pd.read_csv(OUT/"loss.csv.gz")
    np.testing.assert_array_equal(losses.t,f.t.to_numpy()[n:])
    for name,c in [("constant_mean",mu),("constant_median",np.median(y[:n],axis=0))]:
        np.testing.assert_allclose(losses[name],(abs(c-y[n:])/sd).mean(1))
    for arm in ARMS:
        all_losses=[]
        zero=pd.read_csv(OUT/arm/"epoch0/votes.csv.gz",float_precision="round_trip")
        champ=pd.read_csv(OUT/arm/"champion/votes.csv.gz",float_precision="round_trip")
        for s in SEEDS:
            fname=OUT/arm/f"head_{s}_economic.npz"
            if arm=="random":
                assert sha(fname)==sha(REF/fname.name)
            u=zero[zero.seed==s];v=champ[champ.seed==s]
            torch.manual_seed(s)
            init=torch.randn(1,208)*.05 if arm=="random" else torch.zeros(1,208)
            init_w=torch.cat([init,-init])
            p0=torch.nn.functional.linear(x,init_w,torch.zeros(2)).numpy().astype(float)*sd+mu
            np.testing.assert_allclose(u[["buy","sell"]],p0,rtol=1e-11,atol=1e-11)
            with np.load(fname) as ck:
                p=torch.nn.functional.linear(x,torch.from_numpy(ck["w"]),torch.from_numpy(ck["b"])).numpy().astype(float)*sd+mu
            np.testing.assert_allclose(v[["buy","sell"]],p,rtol=1e-11,atol=1e-11)
            assert (side(p)!=side(p0)).sum()==checked.loc[(arm,s),"changed"]
            all_losses.append((abs(p-y[n:])/sd).mean(1))
        np.testing.assert_allclose(losses[arm],np.mean(all_losses,axis=0))


def test_intervals_and_trajectory():
    traj=pd.read_csv(OUT/"trajectory.csv.gz")
    runs=pd.read_csv(OUT/"runs.csv")
    for row in runs.itertuples():
        h=traj[(traj.start==row.start)&(traj.seed==row.seed)]
        np.testing.assert_array_equal(h.epoch,np.arange(row.epoch+1))
        assert (h.buy+h.sell+h.nop==row.monitor).all()
        assert h.changed.iloc[0]==0
        assert abs(h[h.epoch==row.champion].mae.item()-row.normalized_val_mae)<3e-7
    for r in pd.read_csv(OUT/"paired.csv").itertuples():
        assert r.n==1404 and r.weeks==52 and abs((r.mae_a-r.mae_b)-r.delta)<1e-12
